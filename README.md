# 🎙️ Local AI Meeting Notetaker

A fully offline AI-powered meeting assistant built with Streamlit and LangGraph.
Record or upload meeting audio and get automatic transcription, speaker identification,
and intelligent summaries — all running locally on your machine.

## ✨ Features
- **🎤 Live audio recording** or audio file upload (`.wav`, `.mp3`, `.m4a`)
- **🌍 Bilingual support** — English (Whisper base) and Arabic (Whisper medium/large-v3)
- **🗣️ Speaker diarization** — identifies and labels multiple speakers using `pyannote.audio`
- **📝 AI-generated summaries** via Ollama (llama3 for English, ALLaM:7b for Arabic)
- **💬 Chat with your meeting** — ask questions about what was discussed
- **📚 Meeting history** with search and speaker filter
- **🔒 Privacy-first** 100% local processing — no data sent to external cloud APIs 

## 🛠️ Tech Stack
- **UI Framework:** Streamlit
- **Agent Orchestration:** LangGraph
- **Transcription:** faster-whisper
- **Diarization:** pyannote.audio
- **LLM/Summarization:** Ollama (Llama 3 & ALLaM:7b)
- **Local Storage:** SQLite

## 🚀 Setup & Installation

**1. Clone the repository**
```bash
git clone https://github.com/TalhaAkbar-TK/meeting-notetaker-offline.git
cd meeting-notetaker-offline
```

**2. Create and activate a Virtual Environment**
```bash
python -m venv env
source env/bin/activate
# On Windows: env\Scripts\activate
```

**3. Install Dependencies**
```bash
pip install -r requirements.txt
```

**4. Install external tools**
- Install [Ollama](https://ollama.com/) 
- Pull required models:
  ```bash
  ollama run llama3
  # And for Arabic support:
  ollama run iKhalid/ALLaM:7b 
  ```
- Install `ffmpeg` (required for audio processing)
  ```bash
  # on Ubuntu/Debian
  sudo apt install ffmpeg 
  ```

**5. Run the Application**
```bash
streamlit run app.py
```

## 🔒 Optional: Speaker Diarization Setup
To use speaker identification (diarization), you need a HuggingFace account and token. 
1. Create a [Hugging Face](https://huggingface.co/) account and generate an access token.
2. Accept the user agreement for the `pyannote/speaker-diarization-3.1` model.
3. Input the token securely through the app's sidebar menu.
