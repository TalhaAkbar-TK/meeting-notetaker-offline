from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict
import operator
from pydub import AudioSegment
import os
import io
import wave
import torch
import numpy as np
import librosa

# Language models
from faster_whisper import WhisperModel

# Diarization (optional)
try:
    from pyannote.audio import Pipeline
    DIARIZATION_AVAILABLE = True
except ImportError:
    DIARIZATION_AVAILABLE = False
    print("⚠️ pyannote.audio not installed. Diarization disabled.")

# State
class MeetingState(TypedDict):
    audio_bytes: bytes
    audio_path: str
    transcript: str
    diarized_transcript: str
    user_notes: str
    summary: str
    template: str
    autonomy: float
    chat_history: list
    enable_diarization: bool
    speaker_segments: List[Dict]
    language: str  # 'en' or 'ar'

# Model initialization flags
models_initialized = {
    'whisper_en': False,
    'whisper_ar': False,
    'diarization': False
}

# Models (loaded on demand)
whisper_model_en = None
whisper_model_ar = None
diarization_pipeline = None
_hf_token = None

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️ Using device: {device}")

def init_models(hf_token, language='en'):
    """Initialize models based on language"""
    global _hf_token, whisper_model_en, whisper_model_ar
    global models_initialized
    
    _hf_token = hf_token
    
    try:
        if language == 'en' and not models_initialized['whisper_en']:
            print("📄 Loading Whisper model for English...")
            whisper_model_en = WhisperModel(
                "base", 
                device=device, 
                compute_type="int8" if device == "cpu" else "float16"
            )
            models_initialized['whisper_en'] = True
            print("✅ Whisper model loaded for English")
        
        elif language == 'ar' and not models_initialized['whisper_ar']:
            print("📄 Loading Whisper medium model for Arabic...")
            # Use medium model instead of large-v3 (better balance of speed/accuracy and no auth needed)
            # If you want large-v3, you need to pass the token properly
            try:
                # Try large-v3 first if token is available
                if hf_token:
                    print("   Attempting large-v3 with authentication...")
                    # Set token for huggingface_hub
                    os.environ['HF_TOKEN'] = hf_token
                    whisper_model_ar = WhisperModel(
                        "large-v3",
                        device=device,
                        compute_type="int8" if device == "cpu" else "float16",
                        download_root=None,
                        local_files_only=False
                    )
                    print("✅ Whisper large-v3 loaded for Arabic")
                else:
                    raise Exception("No token provided, falling back to medium")
            except Exception as e:
                print(f"   Could not load large-v3: {e}")
                print("   Falling back to medium model (no auth required)...")
                # Fallback to medium (publicly available, no auth needed)
                whisper_model_ar = WhisperModel(
                    "medium",
                    device=device,
                    compute_type="int8" if device == "cpu" else "float16"
                )
                print("✅ Whisper medium model loaded for Arabic")
            
            models_initialized['whisper_ar'] = True
        
        return True
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def init_diarization(hf_token=None):
    """Initialize speaker diarization pipeline"""
    global _hf_token
    if not DIARIZATION_AVAILABLE:
        print("Cannot initialize: pyannote.audio not installed")
        return False
    
    if hf_token:
        _hf_token = hf_token
        # Set environment variable for HuggingFace
        os.environ['HF_TOKEN'] = hf_token
        print("✅ Diarization token saved. Model will load on first use.")
        return True
    return False

def _load_diarization_model():
    """Lazy load the diarization model only when needed"""
    global diarization_pipeline, models_initialized
    
    if diarization_pipeline is not None:
        return True
    
    if _hf_token is None:
        return False
    
    if models_initialized['diarization']:
        return True
    
    try:
        print("📄 Loading diarization model...")
        diarization_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=_hf_token
        )
        if device == "cuda":
            diarization_pipeline.to(torch.device("cuda"))
        models_initialized['diarization'] = True
        print("✅ Diarization model loaded")
        return True
    except Exception as e:
        print(f"❌ Failed to load diarization model: {e}")
        return False

# Diarization functions
def perform_diarization(audio_path: str) -> List[Dict]:
    """Perform speaker diarization"""
    if not _load_diarization_model():
        print("❌ Diarization model not loaded")
        return []
    
    try:
        print(f"🎤 Running diarization on: {audio_path}")
        diarization = diarization_pipeline(audio_path)
        segments = []
        speakers_found = set()
        
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speakers_found.add(speaker)
            segments.append({
                "speaker": speaker,
                "start": turn.start,
                "end": turn.end
            })
        
        print(f"✅ Diarization complete: {len(speakers_found)} speaker(s), {len(segments)} segment(s)")
        
        if len(speakers_found) == 1:
            print("⚠️  Only 1 speaker detected. Audio may contain single speaker or speakers sound similar.")
        
        return segments
    except Exception as e:
        print(f"❌ Diarization error: {e}")
        import traceback
        traceback.print_exc()
        return []

def align_transcript_with_speakers(whisper_segments, speaker_segments):
    """Align Whisper transcript with speaker labels"""
    aligned = []
    for wseg in whisper_segments:
        w_start = wseg.start
        w_end = wseg.end
        w_text = wseg.text.strip()
        if not w_text:
            continue
        
        best_speaker = "Unknown"
        max_overlap = 0
        for sseg in speaker_segments:
            overlap_start = max(w_start, sseg["start"])
            overlap_end = min(w_end, sseg["end"])
            overlap = max(0, overlap_end - overlap_start)
            if overlap > max_overlap:
                max_overlap = overlap
                best_speaker = sseg["speaker"]
        
        aligned.append({
            "speaker": best_speaker,
            "start": w_start,
            "end": w_end,
            "text": w_text
        })
    return aligned

def format_diarized_transcript(aligned_segments: List[Dict]) -> str:
    """Format segments with speaker labels"""
    if not aligned_segments:
        return ""
    formatted = []
    current_speaker = None
    current_text = []
    
    for seg in aligned_segments:
        if seg["speaker"] != current_speaker:
            if current_speaker and current_text:
                formatted.append(f"\n[{current_speaker}]: {' '.join(current_text)}")
            current_speaker = seg["speaker"]
            current_text = [seg["text"]]
        else:
            current_text.append(seg["text"])
    
    if current_speaker and current_text:
        formatted.append(f"\n[{current_speaker}]: {' '.join(current_text)}")
    
    return "\n".join(formatted)

# Transcription functions
def transcribe_english(audio_path: str, enable_diarization: bool) -> dict:
    """Transcribe English audio using Whisper"""
    speaker_segments = []
    
    # Transcribe
    segments, _ = whisper_model_en.transcribe(audio_path, beam_size=5)
    segments_list = list(segments)
    
    if not segments_list:
        return {"transcript": "", "diarized_transcript": "", "speaker_segments": []}
    
    # Basic transcript
    transcript = " ".join([seg.text.strip() for seg in segments_list if seg.text.strip()])
    
    # Diarization if enabled
    diarized_transcript = transcript
    if enable_diarization:
        print("🗣️ Performing speaker diarization...")
        speaker_segments = perform_diarization(audio_path)
        if speaker_segments:
            aligned = align_transcript_with_speakers(segments_list, speaker_segments)
            diarized_transcript = format_diarized_transcript(aligned)
            speaker_segments = aligned
    
    return {
        "transcript": transcript,
        "diarized_transcript": diarized_transcript,
        "speaker_segments": speaker_segments
    }

def transcribe_arabic(audio_path: str, enable_diarization: bool) -> dict:
    """Transcribe Arabic audio using Whisper"""
    try:
        # Transcribe with language forced to Arabic
        segments, _ = whisper_model_ar.transcribe(
            audio_path, 
            beam_size=5,
            language="ar"  # Force Arabic language
        )
        segments_list = list(segments)
        
        if not segments_list:
            return {"transcript": "", "diarized_transcript": "", "speaker_segments": []}
        
        # Basic transcript
        transcript = " ".join([seg.text.strip() for seg in segments_list if seg.text.strip()])
        
        # Diarization for Arabic
        diarized_transcript = transcript
        speaker_segments = []
        
        if enable_diarization:
            print("🗣️ Performing speaker diarization for Arabic...")
            speaker_segments_raw = perform_diarization(audio_path)
            
            if speaker_segments_raw:
                aligned = align_transcript_with_speakers(segments_list, speaker_segments_raw)
                diarized_transcript = format_diarized_transcript(aligned)
                speaker_segments = aligned
        
        return {
            "transcript": transcript,
            "diarized_transcript": diarized_transcript,
            "speaker_segments": speaker_segments
        }
    except Exception as e:
        print(f"Arabic transcription error: {e}")
        import traceback
        traceback.print_exc()
        return {"transcript": f"[Error: {e}]", "diarized_transcript": f"[Error: {e}]", "speaker_segments": []}

# Router function
def router(state: MeetingState) -> str:
    """Route based on state"""
    chat_history = state.get("chat_history", [])
    
    if chat_history and len(chat_history) % 2 == 1:
        return "chat"
    
    if state.get("audio_bytes") or (state.get("audio_path") and os.path.exists(state.get("audio_path", ""))):
        return "transcribe"
    
    if state.get("user_notes") or state.get("transcript"):
        return "summarize"
    
    return END

# Nodes
def transcribe(state: MeetingState) -> MeetingState:
    audio_bytes = state.get("audio_bytes")
    audio_path = state.get("audio_path")
    enable_diarization = state.get("enable_diarization", False)
    language = state.get("language", "en")
    
    temp_path = None
    error_msg = None
    
    try:
        # Prepare audio file
        if audio_bytes:
            if len(audio_bytes) == 0:
                error_msg = "No audio data captured. Check mic permissions."
            elif not isinstance(audio_bytes, bytes):
                error_msg = f"Invalid audio type: {type(audio_bytes)}"
            else:
                pcm_io = io.BytesIO(audio_bytes)
                with wave.open('temp_pcm.wav', 'wb') as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(16000)
                    wav_file.writeframes(pcm_io.getvalue())
                temp_path = 'temp_pcm.wav'
        elif audio_path and os.path.exists(audio_path):
            temp_path = audio_path
        
        if temp_path:
            # Convert to standard WAV format
            audio = AudioSegment.from_file(temp_path)
            audio.export("temp.wav", format="wav")
            
            # Transcribe based on language
            if language == "en":
                if not models_initialized['whisper_en']:
                    error_msg = "English model not initialized. Please initialize in sidebar."
                else:
                    result = transcribe_english("temp.wav", enable_diarization)
                    state["transcript"] = result["transcript"]
                    state["diarized_transcript"] = result["diarized_transcript"]
                    state["speaker_segments"] = result["speaker_segments"]
            
            elif language == "ar":
                if not models_initialized['whisper_ar']:
                    error_msg = "Arabic model not initialized. Please initialize in sidebar."
                else:
                    result = transcribe_arabic("temp.wav", enable_diarization)
                    state["transcript"] = result["transcript"]
                    state["diarized_transcript"] = result["diarized_transcript"]
                    state["speaker_segments"] = result["speaker_segments"]
            else:
                error_msg = f"Unsupported language: {language}"
        else:
            error_msg = "No valid audio path or bytes provided."
            
    except Exception as e:
        error_msg = f"Transcription error: {str(e)}"
    
    if error_msg:
        state["transcript"] = f"[Error: {error_msg}]"
        state["diarized_transcript"] = f"[Error: {error_msg}]"
    
    # Clean up
    for temp in ["temp_pcm.wav", "temp.wav"]:
        if os.path.exists(temp):
            os.remove(temp)
    if temp_path and temp_path != audio_path and os.path.exists(temp_path):
        os.remove(temp_path)
    
    return state

def summarize(state: MeetingState) -> MeetingState:
    template_key = state.get('template', 'Bullets')
    language = state.get('language', 'en')
    content = state.get('diarized_transcript', state.get('transcript', state.get('user_notes', 'No content provided.')))
    
    has_speakers = '[SPEAKER_' in content if content else False
    
    try:
        from langchain_ollama import OllamaLLM
        
        if language == 'ar':
            # Use Ollama ALLaM for Arabic
            llm = OllamaLLM(model="iKhalid/ALLaM:7b", temperature=0.5)
            
            speaker_note = "\nملاحظة: تم اكتشاف متحدثين متعددين. حدد المساهمات حسب المتحدث عند الصلة." if has_speakers else ""
            
            prompt = f"""لخص الاجتماع بتنسيق {template_key}:
المحتوى: {content}
ملاحظات المستخدم: {state.get('user_notes', '')}
ركز على المواضيع الرئيسية والقرارات والإجراءات.{speaker_note}"""
            
            state["summary"] = llm.invoke(prompt)
        
        else:
            # Use Ollama for English
            llm = OllamaLLM(model="llama3", temperature=0.5)
            
            speaker_note = "\nNote: Multiple speakers detected. Identify contributions by speaker where relevant." if has_speakers else ""
            
            prompt = f"""
            Summarize the meeting in {template_key} format: 
            Content: {content}
            User notes: {state.get('user_notes', '')}
            Autonomy: {state['autonomy']} (0=stick to notes, 1=improvise from full context).
            Focus on key topics, decisions, actions.{speaker_note}
            """
            state["summary"] = llm.invoke(prompt)
    
    except Exception as e:
        state["summary"] = f"Error generating summary: {str(e)}"
    
    return state

def chat(state: MeetingState) -> MeetingState:
    """Handle chat queries about the meeting"""
    language = state.get('language', 'en')
    transcript = state.get('diarized_transcript', state.get('transcript', 'No transcript available.'))
    user_notes = state.get('user_notes', 'No notes provided.')
    summary = state.get('summary', 'No summary yet.')
    
    chat_history = state.get('chat_history', [])
    prev_chat = ""
    if len(chat_history) > 1:
        prev_exchanges = []
        for i in range(0, len(chat_history)-1, 2):
            if i+1 < len(chat_history):
                prev_exchanges.append(f"User: {chat_history[i]}\nAssistant: {chat_history[i+1]}")
        prev_chat = "\n\n".join(prev_exchanges)
    
    user_question = chat_history[-1] if chat_history else ""
    
    try:
        from langchain_ollama import OllamaLLM
        
        if language == 'ar':
            # Use Ollama ALLaM for Arabic chat
            llm = OllamaLLM(model="iKhalid/ALLaM:7b", temperature=0.5)
            
            context = f"""النص: {transcript}

ملاحظات المستخدم: {user_notes}

الملخص: {summary}"""
            
            if prev_chat:
                context += f"\n\nالمحادثة السابقة:\n{prev_chat}"
            
            prompt = f"""أنت مساعد اجتماعات مفيد. استخدم سياق الاجتماع المقدم للإجابة على سؤال المستخدم بدقة وإيجاز.

السياق:
{context}

سؤال المستخدم: {user_question}

قدم إجابة واضحة وقابلة للتنفيذ."""
            
            response = llm.invoke(prompt)
            response = str(response).strip()
            if response.startswith(user_question):
                response = response[len(user_question):].strip()
            
            state["chat_history"] = list(state["chat_history"])
            state["chat_history"].append(response)
        
        else:
            # Use Ollama for English chat
            llm = OllamaLLM(model="llama3", temperature=0.5)
            
            context = f"""Transcript: {transcript}

User Notes: {user_notes}

Summary: {summary}"""
            
            if prev_chat:
                context += f"\n\nPrevious conversation:\n{prev_chat}"
            
            prompt = f"""You are a helpful meeting assistant. Use the provided meeting context to answer the user's question accurately and concisely.

Context:
{context}

User Question: {user_question}

Provide a clear, actionable answer. If the transcript includes speaker labels, reference them when relevant. Be direct and helpful."""
            
            response = llm.invoke(prompt)
            response = str(response).strip()
            if response.startswith(user_question):
                response = response[len(user_question):].strip()
            
            state["chat_history"] = list(state["chat_history"])
            state["chat_history"].append(response)
    
    except Exception as e:
        state["chat_history"] = list(state["chat_history"])
        state["chat_history"].append(f"Error: {str(e)}")
    
    return state

# Graph
workflow = StateGraph(MeetingState)
workflow.add_node("transcribe", transcribe)
workflow.add_node("summarize", summarize)
workflow.add_node("chat", chat)

workflow.add_node("start", lambda s: s)
workflow.set_entry_point("start")

workflow.add_conditional_edges(
    "start",
    router,
    {
        "transcribe": "transcribe", 
        "summarize": "summarize", 
        "chat": "chat",
        END: END
    }
)

workflow.add_edge("transcribe", "summarize")
workflow.add_edge("summarize", END)
workflow.add_edge("chat", END)

app = workflow.compile()