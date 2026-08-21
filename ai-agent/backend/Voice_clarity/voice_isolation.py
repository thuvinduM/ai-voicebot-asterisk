import pyaudio
import wave
import tempfile
import sys
import keyboard


def voice_recording():
    temp_file = tempfile.NamedTemporaryFile(suffix=".wav")

    sample_rate = 16000
    bits_per_sample = 16
    chunk_size = 1024
    audio_format = pyaudio.paInt16
    channels = 1

    frames = []
    def callback(in_data, frame_count, time_info, status):
        return None,pyaudio.paContinue
    
    audio = pyaudio.PyAudio()

    print("press 's' to start")
    keyboard.wait('s')

    stream = audio.open(format=audio_format, channels=channels, rate=sample_rate,input=True,frames_per_buffer=chunk_size)

    print("Press 'q' to stop recording")

    while True:
        data =stream.read(chunk_size)
        frames.append(data)

        if keyboard.is_pressed('q'):
            print("Recording stopped")
            break
    
    stream.stop_stream()
    stream.close()

    print("Playback Audio.......")

    playback_stream = audio.open(format=audio_format,channels=channels,rate=sample_rate,output=True)

    for frame in frames:
        playback_stream.write(frame)
    
    print("Audio Ended!!!....")

    playback_stream.stop_stream()
    playback_stream.close()
    audio.terminate()




if __name__ == "__main__":
    voice_recording()
