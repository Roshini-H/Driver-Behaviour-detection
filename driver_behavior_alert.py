import tensorflow as tf
import numpy as np
import cv2
import threading
import pygame

# Load the model
model = tf.keras.models.load_model('driver_behavior_model.h5')

# Class labels from your dataset
class_names = ['safe_driving', 'texting_phone', 'talking_phone', 'turning', 'other_activities']

# Only these behaviors are considered safe
safe_behaviors = {'safe_driving', 'other_activities'}

# Initialize alert status
alert_playing = False

# Initialize sound
def play_alert_sound(sound_file):
    pygame.mixer.init()
    pygame.mixer.music.load(sound_file)
    pygame.mixer.music.play(-1)

def stop_alert_sound():
    if pygame.mixer.get_init():
        pygame.mixer.music.stop()
        pygame.mixer.quit()

# Start webcam
cap = cv2.VideoCapture(0)
print("Press 'q' to quit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img = cv2.resize(frame, (224, 224))
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)

        preds = model.predict(img, verbose=0)
        class_id = np.argmax(preds)
        current_behavior = class_names[class_id]
        confidence = float(preds[0][class_id])

        # Check if behavior is safe
        is_safe = current_behavior in safe_behaviors

        # Play or stop alert
        if not is_safe and not alert_playing:
            threading.Thread(target=play_alert_sound, args=("alert.mp3",), daemon=True).start()
            alert_playing = True
        elif is_safe and alert_playing:
            stop_alert_sound()
            alert_playing = False

        #  Colors & Text
        color = (0, 255, 0) if is_safe else (0, 0, 255)
        status_text = "SAFE – NO ALERT" if is_safe else "UNSAFE – ALERT ON"

        # Draw on frame
        cv2.putText(frame, f'Behavior: {current_behavior}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f'Confidence: {confidence * 100:.1f}%', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(frame, f'Status: {status_text}', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)

        # Border color if unsafe
        if not is_safe:
            cv2.rectangle(frame, (0, 0), (frame.shape[1]-1, frame.shape[0]-1), (0, 0, 255), 5)

        cv2.imshow('Driver Behavior Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    if alert_playing:
        stop_alert_sound()
    cap.release()
    cv2.destroyAllWindows()
    print("Stopped.")

