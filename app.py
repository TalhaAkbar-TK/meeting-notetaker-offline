import streamlit as st
import pandas as pd
import sqlite3
from datetime import datetime
from workflow import app as graph_app, init_diarization, init_models
import os

# DB helpers (thread-safe)
def get_connection():
    return sqlite3.connect('meetings.db', check_same_thread=False)

def init_db():
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
    CREATE TABLE IF NOT EXISTS meetings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT,
        audio_path TEXT,
        transcript TEXT,
        diarized_transcript TEXT,
        user_notes TEXT,
        summary TEXT,
        template TEXT,
        autonomy_level REAL,
        has_diarization BOOLEAN DEFAULT 0,
        language TEXT DEFAULT 'en'
    )
    ''')
    conn.commit()
    conn.close()

def save_meeting(state):
    conn = get_connection()
    c = conn.cursor()
    has_diarization = bool(state.get('diarized_transcript') and 
                          '[SPEAKER_' in state.get('diarized_transcript', ''))
    c.execute('''
    INSERT INTO meetings (date, audio_path, transcript, diarized_transcript, user_notes, 
                         summary, template, autonomy_level, has_diarization, language)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (datetime.now().isoformat(), 
          state.get('audio_path', ''), 
          state.get('transcript', ''),
          state.get('diarized_transcript', ''),
          state.get('user_notes', ''), 
          state.get('summary', ''), 
          state.get('template', ''), 
          state.get('autonomy', 0.5),
          has_diarization,
          state.get('language', 'en')))
    conn.commit()
    conn.close()

@st.cache_data(ttl=300)
def get_meetings_df():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM meetings ORDER BY date DESC LIMIT 10", conn)
    conn.close()
    return df

# Init DB
init_db()

# Initialize session state
if "recorded_audio" not in st.session_state:
    st.session_state.recorded_audio = None
if "current_state" not in st.session_state:
    st.session_state.current_state = None
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "diarization_initialized" not in st.session_state:
    st.session_state.diarization_initialized = False
if "models_initialized" not in st.session_state:
    st.session_state.models_initialized = {'en': False, 'ar': False}

# Templates
TEMPLATES = {
    "Bullets": "Bullet points with key topics, decisions, actions.",
    "Agenda": "Structured by agenda items: Discussion, Outcomes.",
    "Paragraphs": "Narrative summary in paragraphs."
}

st.title("🎙️ Local AI Meeting Notetaker (English + Arabic)")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Language Selection
    st.subheader("🌍 Language")
    selected_language = st.selectbox(
        "Meeting Language",
        options=["English", "Arabic / العربية"],
        index=0
    )
    language_code = "en" if selected_language == "English" else "ar"
    
    # Model Initialization
    st.subheader("🤖 Model Setup")
    
    # Show what model will be used
    if selected_language == "English":
        st.info("📦 Whisper (base) for transcription\n📝 Ollama llama3 for summaries")
    else:
        st.info("📦 Whisper (medium/large-v3*) for transcription\n📝 Ollama ALLaM:7b for summaries\n\n*large-v3 if HF token provided, otherwise medium")
    
    hf_token = st.text_input("HuggingFace Token (Optional)", type="password", key="hf_token_main", 
                             help="Required only for speaker diarization")
    
    if st.button("Initialize Models"):
        with st.spinner(f"Loading {selected_language} models..."):
            result = init_models(hf_token if hf_token else None, language_code)
            if result:
                st.session_state.models_initialized[language_code] = True
                st.success(f"✅ {selected_language} models initialized!")
                st.rerun()
            else:
                st.error("❌ Failed to initialize. Check terminal for details.")
    
    # Show initialization status
    if st.session_state.models_initialized.get(language_code, False):
        st.success(f"✅ {selected_language} ready")
    else:
        st.warning(f"⚠️ Initialize {selected_language} models above")
    
    st.divider()
    
    # Diarization Settings
    st.subheader("🗣️ Speaker Diarization")
    enable_diarization = st.checkbox(
        "Enable Speaker Identification", 
        value=False,
        help="Identify and label different speakers in the meeting"
    )
    
    if enable_diarization and not st.session_state.diarization_initialized:
        st.warning("⚠️ Diarization requires setup")
        with st.expander("Setup Instructions"):
            st.markdown("""
            **To enable speaker diarization:**
            
            1. Get a HuggingFace token and enter it above
            
            2. Accept model agreement:
               - Visit https://huggingface.co/pyannote/speaker-diarization-3.1
               - Accept the user agreement
            
            3. Click button below to initialize
            """)
        
        if st.button("Initialize Diarization"):
            if hf_token:
                result = init_diarization(hf_token)
                if result:
                    st.session_state.diarization_initialized = True
                    st.success("✅ Diarization token saved!")
                    st.rerun()
                else:
                    st.error("❌ Failed to initialize diarization.")
            else:
                st.error("Please enter HuggingFace token above")
    
    elif enable_diarization and st.session_state.diarization_initialized:
        st.success("✅ Speaker diarization enabled")
    
    st.divider()
    
    # Summary Settings
    st.subheader("📄 Summary Settings")
    selected_template = st.selectbox("Summary Template", list(TEMPLATES.keys()), index=0)
    autonomy = st.slider("AI Autonomy (0=Strict to Notes, 1=Creative)", 0.0, 1.0, 0.5)
    
    st.divider()
    
    if st.button("🗑️ Clear History"):
        conn = get_connection()
        c = conn.cursor()
        c.execute("DELETE FROM meetings")
        conn.commit()
        conn.close()
        st.cache_data.clear()
        st.rerun()

# New Meeting
st.header("🔹 Start a New Meeting")

# Language and model status
if not st.session_state.models_initialized.get(language_code, False):
    st.error(f"⚠️ Please initialize {selected_language} models in the sidebar first!")
else:
    st.success(f"✅ {selected_language} models ready")

# Diarization info
if enable_diarization and st.session_state.diarization_initialized:
    st.info("🗣️ Speaker diarization is enabled. Multiple speakers will be identified automatically.")
elif enable_diarization and not st.session_state.diarization_initialized:
    st.warning("⚠️ Configure diarization in the sidebar to enable speaker identification.")

input_mode = st.radio("Input Mode", ["Live Mic Recording", "Upload Audio File"], index=0)

audio_path = None
if input_mode == "Live Mic Recording":
    st.info("Click 'START' to record. Speak clearly, then click 'STOP' to finish recording.")
    
    audio_bytes = st.audio_input("Record Audio", key="live_audio_input")
    
    if audio_bytes is not None:
        st.session_state.recorded_audio = audio_bytes.getvalue()
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        audio_path = f"/tmp/live_recording_{timestamp}.wav"
        with open(audio_path, "wb") as f:
            f.write(st.session_state.recorded_audio)
        st.audio(st.session_state.recorded_audio)
        st.success(f"✅ Live audio saved to backend: {audio_path} ({len(st.session_state.recorded_audio)} bytes)")
    else:
        st.info("Click the microphone icon above to start recording.")
        
else:
    st.info("Upload a .wav, .mp3, or .m4a file recorded externally.")
    uploaded_file = st.file_uploader("Choose Audio File", type=['wav', 'mp3', 'm4a'])
    if uploaded_file is not None:
        audio_bytes = uploaded_file.read()
        if isinstance(audio_bytes, bytes) and len(audio_bytes) > 0:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            ext = uploaded_file.type.split('/')[-1] if '/' in uploaded_file.type else 'wav'
            audio_path = f"/tmp/upload_recording_{timestamp}.{ext}"
            with open(audio_path, "wb") as f:
                f.write(audio_bytes)
            st.audio(audio_bytes)
            st.success(f"✅ Uploaded audio saved to backend: {audio_path} ({len(audio_bytes)} bytes)")
        else:
            st.error(f"❌ Uploaded audio invalid: len={len(audio_bytes) if isinstance(audio_bytes, bytes) else 'N/A'}.")

# Always show notes
user_notes = st.text_area(
    "Quick Notes During Meeting", 
    height=200, 
    key="notes", 
    placeholder="Add your notes here (optional, but recommended for better summaries)..."
)

# Status
if audio_path and os.path.exists(audio_path):
    file_size = os.path.getsize(audio_path)
    st.success(f"✅ Backend file ready: {audio_path} ({file_size} bytes)")
    audio_status = "with audio"
else:
    st.warning("⚠️ No audio file saved. Will summarize notes only.")
    audio_status = "notes only"

# Process button
process_label = "End Meeting & Transcribe/Summarize"
if enable_diarization and st.session_state.diarization_initialized:
    process_label += " (with Speaker ID)"

if st.button(process_label, key="process"):
    # Check if models are initialized
    if not st.session_state.models_initialized.get(language_code, False):
        st.error(f"❌ Please initialize {selected_language} models in the sidebar first!")
    # Check if diarization is enabled but not initialized
    elif enable_diarization and not st.session_state.diarization_initialized:
        st.error("❌ Please initialize speaker diarization in the sidebar first!")
    else:
        with st.spinner(f"Processing {audio_status}..."):
            state = {
                "audio_path": audio_path if audio_path and os.path.exists(audio_path) else None,
                "audio_bytes": None,
                "user_notes": user_notes,
                "template": selected_template,
                "autonomy": autonomy,
                "chat_history": [],
                "transcript": "",
                "diarized_transcript": "",
                "summary": "",
                "enable_diarization": enable_diarization and st.session_state.diarization_initialized,
                "speaker_segments": [],
                "language": language_code
            }
            
            if not state["audio_path"]:
                state["transcript"] = f"No audio recorded—summarizing from notes: {user_notes or 'No notes provided.'}"
                state["diarized_transcript"] = state["transcript"]
            
            result = graph_app.invoke(state)
            st.session_state.current_state = result
            st.session_state.chat_messages = []

        # Display results
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📝 Basic Transcript")
            st.write(result.get("transcript", "No transcript available."))
        
        with col2:
            if result.get("diarized_transcript") and result.get("diarized_transcript") != result.get("transcript"):
                st.subheader("🗣️ Transcript with Speakers")
                st.write(result.get("diarized_transcript", "No diarized transcript available."))
                
                # Show speaker statistics if available
                if result.get("speaker_segments"):
                    speakers = set(seg["speaker"] for seg in result["speaker_segments"])
                    st.info(f"👥 Detected {len(speakers)} speaker(s): {', '.join(sorted(speakers))}")
                    
                    # Show segment count per speaker
                    speaker_counts = {}
                    for seg in result["speaker_segments"]:
                        spk = seg["speaker"]
                        speaker_counts[spk] = speaker_counts.get(spk, 0) + 1
                    
                    st.write("**Segments per speaker:**")
                    for spk, count in sorted(speaker_counts.items()):
                        st.write(f"- {spk}: {count} segments")
                else:
                    st.warning("⚠️ No speaker segments found")
            else:
                st.subheader("🗣️ Speaker Identification")
                if enable_diarization:
                    st.warning("⚠️ Diarization was enabled but no multiple speakers detected. Possible reasons:")
                    st.write("- Only one person speaking")
                    st.write("- Speakers sound very similar")
                    st.write("- Audio quality too low")
                    st.write("- Audio too short (<30 seconds)")
                else:
                    st.info("ℹ️ Speaker diarization not enabled for this meeting.")

        st.subheader("📊 Summary")
        st.write(result.get("summary", "No summary generated—check notes/audio."))

        save_meeting(result)
        st.cache_data.clear()
        st.success("✅ Saved to history!")
        
        # Clean up temp file
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)

# Chat Section
if st.session_state.current_state is not None:
    st.header("💬 Chat with Notes")
    
    # Show if this meeting has speaker info
    if (st.session_state.current_state.get("diarized_transcript") and 
        '[SPEAKER_' in st.session_state.current_state.get("diarized_transcript", "")):
        st.caption("💡 This meeting has speaker identification. You can ask about specific speakers!")
    
    # Display chat history
    for i, msg in enumerate(st.session_state.chat_messages):
        if i % 2 == 0:  # User message
            st.chat_message("user").write(msg)
        else:  # Assistant message
            st.chat_message("assistant").write(msg)
    
    # Chat input
    chat_input = st.chat_input("Ask about the meeting (e.g., 'What did SPEAKER_00 say?')")
    if chat_input:
        # Prepare state for chat
        state = {
            "transcript": st.session_state.current_state.get("transcript", ""),
            "diarized_transcript": st.session_state.current_state.get("diarized_transcript", ""),
            "user_notes": st.session_state.current_state.get("user_notes", ""),
            "summary": st.session_state.current_state.get("summary", ""),
            "template": st.session_state.current_state.get("template", "Bullets"),
            "autonomy": st.session_state.current_state.get("autonomy", 0.5),
            "chat_history": st.session_state.chat_messages + [chat_input],
            "audio_path": None,
            "audio_bytes": None,
            "enable_diarization": False,
            "language": st.session_state.current_state.get("language", "en")
        }
        
        with st.spinner("AI responding..."):
            result = graph_app.invoke(state)
        
        # Update state and messages
        st.session_state.current_state = result
        st.session_state.chat_messages = result["chat_history"].copy()
        
        st.rerun()

# History
st.header("📚 Meeting History")
try:
    df = get_meetings_df()
    if not df.empty:
        # Add speaker filter
        col1, col2 = st.columns([3, 1])
        with col1:
            search_query = st.text_input("Search...", key="search")
        with col2:
            show_only_multi_speaker = st.checkbox("Only multi-speaker", value=False)
        
        if show_only_multi_speaker:
            df = df[df['has_diarization'] == 1]
        
        if search_query:
            mask = df['transcript'].str.contains(search_query, case=False, na=False) | \
                   df['summary'].str.contains(search_query, case=False, na=False)
            if 'diarized_transcript' in df.columns:
                mask = mask | df['diarized_transcript'].str.contains(search_query, case=False, na=False)
            df = df[mask]
        
        for _, row in df.iterrows():
            # Create title with speaker indicator
            title = f"📅 Meeting {row['date'][:16]}"
            if row.get('has_diarization'):
                title += " 🗣️"
            if row.get('language') == 'ar':
                title += " 🇸🇦"
            
            with st.expander(title):
                st.write("**Notes:**", row['user_notes'])
                
                # Show both transcripts if diarization available
                if row.get('has_diarization') and row.get('diarized_transcript'):
                    tab1, tab2 = st.tabs(["With Speakers", "Basic"])
                    with tab1:
                        transcript_display = row['diarized_transcript'][:800] + "..." if len(str(row['diarized_transcript'])) > 800 else row['diarized_transcript']
                        st.write("**Transcript (with speakers):**", transcript_display)
                    with tab2:
                        transcript_display = row['transcript'][:800] + "..." if len(str(row['transcript'])) > 800 else row['transcript']
                        st.write("**Transcript:**", transcript_display)
                else:
                    transcript_display = row['transcript'][:800] + "..." if len(str(row['transcript'])) > 800 else row['transcript']
                    st.write("**Transcript:**", transcript_display)
                
                st.write("**Summary:**", row['summary'])
                
                if st.button(f"Chat with this meeting", key=f"chat_{row['id']}"):
                    st.session_state.current_state = {
                        "transcript": row['transcript'],
                        "diarized_transcript": row.get('diarized_transcript', row['transcript']),
                        "user_notes": row['user_notes'],
                        "summary": row['summary'],
                        "chat_history": [],
                        "template": row['template'],
                        "autonomy": row['autonomy_level'],
                        "language": row.get('language', 'en')
                    }
                    st.session_state.chat_messages = []
                    st.rerun()
    else:
        st.info("No meetings yet. Record one above!")
except Exception as e:
    st.error(f"DB query error: {e}")

# Footer with info
st.divider()
st.caption("💡 Whisper for transcription | Ollama (llama3/ALLaM:7b) for summaries")
st.caption("🔒 HuggingFace token only required for speaker diarization")