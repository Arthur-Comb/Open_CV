import numpy as np
import cv2
import os
import threading


class MotionDetector:
    def __init__(self, params, interactive=False):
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
        self.cap = None
        self.movement_detected = False
        self.interactive = interactive
        self.stopped = False
        self.thread = None
        self.reset = True
        self.started = False
        self.frame = None
        
    def start(self):
        self.cap = cv2.VideoCapture(0)
        self.started = True
        return self.cap.isOpened()
        
    def stop(self):
        self.started = False
        self.stopped = True
        if self.thread is not None:
            self.thread.join()
        self.cap.release()
        if self.interactive:
            cv2.destroyAllWindows()
        
    def update_capture(self):
        ret, self.frame = self.cap.read()
        return ret
            
    def reset_motion(self):
        self.initial_frame = None
        self.move_frame_nb = 0
        self.movement_detected = False


    def initialize_reference_frame(self):
        self.initial_frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        self.initial_frame = cv2.GaussianBlur(self.initial_frame, (self.kernel_size, self.kernel_size), self.sigmaX)
        self.move_map = np.zeros(self.initial_frame.shape[:2], dtype=np.float32)

    def detect_motion(self):
        if self.initial_frame is None:
            self.initialize_reference_frame()

        frame_gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        frame_gray = cv2.GaussianBlur(frame_gray, (self.kernel_size, self.kernel_size), self.sigmaX)

        frame_diff = cv2.absdiff(self.initial_frame, frame_gray)
        frame_mask = cv2.threshold(frame_diff, self.thresh_diff_move, 255, cv2.THRESH_BINARY)[1]
        frame_mask = cv2.morphologyEx(frame_mask, cv2.MORPH_CLOSE, self.kernel_closing)

        # Commentez ces lignes si vous ne souhaitez exclure aucune zone.
        frame_mask[:self.x_min, :] = 0
        frame_mask[self.x_max:, :] = 0

        self.move_map += frame_mask

        if np.sum(frame_mask) > self.surface:
            self.move_frame_nb += 1
            
        if self.move_frame_nb > 10:
            movement_detected = True

        contours, _ = cv2.findContours(frame_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) > self.surface:
                x, y, w, h = cv2.boundingRect(c)
                cv2.rectangle(self.frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        if self.interactive:
            cv2.imshow('Frame_diff', frame_diff)
            cv2.imshow('Frame_mask', frame_mask)
            cv2.imshow('Webcam', self.frame)

    def run(self):
        self.thread = threading.Thread(target=self._run)
        self.thread.start()
        
    def _run(self):
        if not self.start():
            return
        
        while not self.stopped:
            self.update_capture()
            self.detect_motion()

def main(params):
    detector = MotionDetector(params, interactive=True)
       
    print("Démarrage webcam")
    if not detector.start():
        print("Erreur lors de l'ouverture de la webcam")
        return None
    
    print("Webcam ouverte")
    print("Appuyez sur 's' pour demarrer la detection de mouvement.")
    print("Appuyez sur 'f' pour arreter la detection de mouvement.")
    print("Appuyez sur 'q' pour quitter.", flush=True)

    detection_active = False

    while True:
        if not detector.update_capture():
            break

        if detection_active:
            detector.detect_motion()
        else:
            cv2.imshow('Webcam', detector.frame)
            
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('s') and not detection_active:
            print("Détection de mouvement démarrée.", flush=True)
            detection_active = True
        elif key == ord('f') and detection_active:
            print("Détection de mouvement arrêtée.", flush=True)
            print(f"Nombre de détections: {detector.move_frame_nb}", flush=True)
            detector.reset_motion()
            detection_active = False

    detector.stop()
    
def non_interactive_main(params):
    detector = MotionDetector(params)
    
    print("Démarrage webcam")
    detector.run()
    while not detector.started:
        continue
    print("Webcam ouverte")
    print("Appuyez sur 's' pour demarrer la detection de mouvement.")
    print("Appuyez sur 'f' pour arreter la detection de mouvement.")
    print("Appuyez sur 'q' pour quitter.", flush=True)
    
    detection_active = False

    while True:
        cv2.imshow('Webcam', detector.frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('s') and not detection_active:
            print("Détection de mouvement démarrée.", flush=True)
            detection_active = True
        elif key == ord('f') and detection_active:
            print("Détection de mouvement arrêtée.", flush=True)
            print(f"Nombre de détections: {detector.move_frame_nb}", flush=True)
            detector.reset_motion()
            detection_active = False

    detector.stop()


if __name__ == '__main__':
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
    
    non_interactive_main(params)