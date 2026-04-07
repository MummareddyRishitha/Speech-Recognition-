import sounddevice as sd
import numpy as np
import speech_recognition as sr
import wave
from gtts import gTTS
import os
from deep_translator import GoogleTranslator

# Function to record audio
def record_audio(duration=5, fs=16000):
    print("Recording...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()
    print("Recording finished.")
    return np.squeeze(audio), fs

# Save audio to WAV
def save_audio_to_wav(audio_data, filename, sample_rate=16000):
    audio_data = (audio_data * 32767).astype(np.int16)
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_data.tobytes())

# Speech to text
def audio_to_text(audio_file):
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_file) as source:
        audio = recognizer.record(source)
        try:
            return recognizer.recognize_google(audio)
        except:
            return "Could not understand audio"

# Text to speech
def generate_speech(text, lang='en'):
    tts = gTTS(text=text, lang=lang)
    audio_file = 'output_speech.mp3'
    tts.save(audio_file)
    print(f"Speech saved as {audio_file}")
    os.system(f"start {audio_file}")

# Translation (FIXED)
def translate_text(text, dest_lang):
    try:
        return GoogleTranslator(source='auto', target=dest_lang).translate(text)
    except Exception as e:
        return f"Translation error: {e}"

# Main loop
while True:
    audio_data, fs = record_audio(duration=5)

    filename = 'real_time_audio.wav'
    save_audio_to_wav(audio_data, filename, sample_rate=fs)

    recognized_text = audio_to_text(filename)
    print("Recognized Text:", recognized_text)

    dest_language = input("Enter language code (fr, hi, te, etc): ")

    translated_text = translate_text(recognized_text, dest_language)
    print("Translated Text:", translated_text)

    generate_speech(translated_text, lang=dest_language)

    if input("Press Enter to continue or 'q' to quit: ").lower() == 'q':
        break