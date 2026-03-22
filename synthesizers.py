import pyttsx3
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
from datasets import load_dataset
import torch
import soundfile as sf

class TraditionalTTS:
    def __init__(self):
        # pyttsx3 acts as a traditional concatenative/parametric engine
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)

    def synthesize(self, text, output_path):
        """Synthesize text and save as wave file."""
        self.engine.save_to_file(text, output_path)
        self.engine.runAndWait()


class DeepLearningTTS:
    def __init__(self):
        # Load SpeechT5 models
        self.processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
        self.model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts")
        self.vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")
        
        # Load a speaker embedding (x-vector) for voice characteristics
        import os, urllib.request, numpy as np
        xvector_path = "xvector.npy"
        if not os.path.exists(xvector_path):
            print("Downloading default speaker embedding. This might take a moment...")
            url = "https://huggingface.co/datasets/Xenova/cmu-arctic-xvectors/resolve/main/cmu_us_awb_arctic/cmu_us_awb_arctic-a0001.npy"
            try:
                urllib.request.urlretrieve(url, xvector_path)
            except Exception as e:
                print(f"Failed to download xvector: {e}. Using a fallback random tensor.")
        
        if os.path.exists(xvector_path):
            self.speaker_embeddings = torch.tensor(np.load(xvector_path)).unsqueeze(0)
        else:
            self.speaker_embeddings = torch.randn(1, 512)

    def synthesize(self, text, output_path):
        """Synthesize text using SpeechT5 and save as wave file."""
        inputs = self.processor(text=text, return_tensors="pt")
        speech = self.model.generate_speech(inputs["input_ids"], self.speaker_embeddings, vocoder=self.vocoder)
        sf.write(output_path, speech.numpy(), samplerate=16000)

if __name__ == "__main__":
    import threading
    
    trad_tts = TraditionalTTS()
    text = "Hello, this is a quick synthesis test."
    trad_tts.synthesize(text, "test_trad.wav")
    print("Saved test_trad.wav")
    
    dl_tts = DeepLearningTTS()
    dl_tts.synthesize(text, "test_dl.wav")
    print("Saved test_dl.wav")
