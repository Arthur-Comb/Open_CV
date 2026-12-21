import numpy as np
import cv2
import os


class MotionDetector:
    def __init__(self, params):
        self.params = params
        self.move_frame_nb = 0
        self.move_map = None
        self.kernel_size = params['kernel_size']
        self.thresh_diff_move = params['thresh_diff_move']
        self.sigmaX = params['sigmaX']
        self.x_min = params['x_min']
        self.x_max = params['x_max']
        self.thresh_move_mask = params['thresh_move_mask']
        self.kernel_closing = params['kernel_closing']
        self.kernel_dilate = params['kernel_dilate']
        self.kernel_erode = params['kernel_erode']
        self.surface = params['surface']
        self.initial_frame = None

    def initialize_reference_frame(self, frame):
        self.initial_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.initial_frame = cv2.GaussianBlur(self.initial_frame, (self.kernel_size, self.kernel_size), self.sigmaX)
        self.move_map = np.zeros(self.initial_frame.shape[:2], dtype=np.float32)

    def detect_motion(self, frame):
        if self.initial_frame is None:
            return frame, False

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_gray = cv2.GaussianBlur(frame_gray, (self.kernel_size, self.kernel_size), self.sigmaX)

        frame_diff = cv2.absdiff(self.initial_frame, frame_gray)
        frame_mask = cv2.threshold(frame_diff, self.thresh_diff_move, 255, cv2.THRESH_BINARY)[1]
        frame_mask = cv2.morphologyEx(frame_mask, cv2.MORPH_CLOSE, self.kernel_closing)

        # Commentez ces lignes si vous ne souhaitez exclure aucune zone.
        frame_mask[:self.x_min, :] = 0
        frame_mask[self.x_max:, :] = 0

        self.move_map += frame_mask

        movement_detected = False
        if np.sum(frame_mask) > self.surface:
            self.move_frame_nb += 1
            movement_detected = True

        contours, _ = cv2.findContours(frame_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) > self.surface:
                x, y, w, h = cv2.boundingRect(c)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow('Frame_diff', frame_diff)
        cv2.imshow('Frame_mask', frame_mask)
        return frame, movement_detected


def capture_webcam_motion(output_path, params):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erreur lors de l'ouverture de la webcam")
        return None

    detector = MotionDetector(params)
    print(
        "Webcam ouverte\nAppuyez sur 's' pour démarrer la détection de mouvement.\nAppuyez sur 'f' pour arrêter la détection de mouvement.\nAppuyez sur 'q' pour quitter.")

    detection_active = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if detection_active:
            if detector.initial_frame is None:
                detector.initialize_reference_frame(frame)

            frame, movement_detected = detector.detect_motion(frame)
            if movement_detected:
                print("Un mouvement est détecté")
            else:
                print("Aucun mouvement détecté")

        cv2.imshow('Webcam', frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('s'):
            print("Détection de mouvement démarrée.")
            detector = MotionDetector(params)  # Réinitialiser le détecteur pour une nouvelle détection
            detection_active = True
        elif key == ord('f'):
            print("Détection de mouvement arrêtée.")
            detection_active = False

    cap.release()
    cv2.destroyAllWindows()


# Paramètres d'initialisation
params = {
    'kernel_size': 5,
    'thresh_diff_move': 10,
    'sigmaX': 0,
    'x_min': 180,  # Ne pas exclure de zone
    'x_max': 280,  # Ne pas exclure de zone
    'thresh_move_mask': 30,
    'kernel_closing': np.ones((3, 3), np.uint8),
    'kernel_dilate': np.ones((7, 7), np.uint8),
    'kernel_erode': np.ones((5, 5), np.uint8),
    'surface': 50,
}

saved_videos_path = 'videos'
os.makedirs(saved_videos_path, exist_ok=True)

capture_webcam_motion(saved_videos_path, params)