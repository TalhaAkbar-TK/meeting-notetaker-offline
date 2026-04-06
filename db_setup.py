import sqlite3
from datetime import datetime

conn = sqlite3.connect('meetings.db')
c = conn.cursor()

# Create main meetings table with diarization support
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
    has_diarization BOOLEAN DEFAULT 0
)
''')

# Create speaker segments table for detailed speaker info
c.execute('''
CREATE TABLE IF NOT EXISTS speaker_segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER,
    speaker TEXT,
    start_time REAL,
    end_time REAL,
    text TEXT,
    FOREIGN KEY (meeting_id) REFERENCES meetings (id) ON DELETE CASCADE
)
''')

# Create index for faster queries
c.execute('''
CREATE INDEX IF NOT EXISTS idx_meeting_date ON meetings(date DESC)
''')

c.execute('''
CREATE INDEX IF NOT EXISTS idx_speaker_meeting ON speaker_segments(meeting_id)
''')

conn.commit()
conn.close()
print("✅ DB initialized: meetings.db created with diarization support.")