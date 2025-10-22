import pygame

def play_alert_sound(sound_path):
    pygame.mixer.init()
    pygame.mixer.music.load(sound_path)
    pygame.mixer.music.play(-1)  # Loop the sound

def stop_alert_sound():
    pygame.mixer.music.stop()
