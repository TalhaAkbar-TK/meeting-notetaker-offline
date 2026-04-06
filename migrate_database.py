import sqlite3
import os

def migrate_database():
    """Migrate existing meetings.db to support speaker diarization"""
    
    db_path = 'meetings.db'
    
    if not os.path.exists(db_path):
        print("❌ No existing meetings.db found. Run db_setup.py instead.")
        return
    
    print("🔄 Starting database migration...")
    
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    try:
        # Check if migration is needed
        c.execute("PRAGMA table_info(meetings)")
        columns = [col[1] for col in c.fetchall()]
        
        needs_migration = False
        
        # Add diarized_transcript column if missing
        if 'diarized_transcript' not in columns:
            print("➕ Adding 'diarized_transcript' column...")
            c.execute("ALTER TABLE meetings ADD COLUMN diarized_transcript TEXT")
            needs_migration = True
        
        # Add has_diarization column if missing
        if 'has_diarization' not in columns:
            print("➕ Adding 'has_diarization' column...")
            c.execute("ALTER TABLE meetings ADD COLUMN has_diarization BOOLEAN DEFAULT 0")
            needs_migration = True
        
        # Add language column if missing
        if 'language' not in columns:
            print("➕ Adding 'language' column...")
            c.execute("ALTER TABLE meetings ADD COLUMN language TEXT DEFAULT 'en'")
            needs_migration = True
        
        # Create speaker_segments table if it doesn't exist
        c.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name='speaker_segments'
        """)
        if not c.fetchone():
            print("➕ Creating 'speaker_segments' table...")
            c.execute('''
            CREATE TABLE speaker_segments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id INTEGER,
                speaker TEXT,
                start_time REAL,
                end_time REAL,
                text TEXT,
                FOREIGN KEY (meeting_id) REFERENCES meetings (id) ON DELETE CASCADE
            )
            ''')
            needs_migration = True
        
        # Create indexes if they don't exist
        c.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='index' AND name='idx_meeting_date'
        """)
        if not c.fetchone():
            print("➕ Creating index on meetings.date...")
            c.execute("CREATE INDEX idx_meeting_date ON meetings(date DESC)")
            needs_migration = True
        
        c.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='index' AND name='idx_speaker_meeting'
        """)
        if not c.fetchone():
            print("➕ Creating index on speaker_segments.meeting_id...")
            c.execute("CREATE INDEX idx_speaker_meeting ON speaker_segments(meeting_id)")
            needs_migration = True
        
        # Copy existing transcripts to diarized_transcript field
        if needs_migration:
            print("📝 Copying existing transcripts to new field...")
            c.execute("""
                UPDATE meetings 
                SET diarized_transcript = transcript 
                WHERE diarized_transcript IS NULL AND transcript IS NOT NULL
            """)
        
        conn.commit()
        
        if needs_migration:
            print("✅ Migration completed successfully!")
            print("\n📊 Database Statistics:")
            c.execute("SELECT COUNT(*) FROM meetings")
            meeting_count = c.fetchone()[0]
            print(f"   - Total meetings: {meeting_count}")
            c.execute("SELECT COUNT(*) FROM speaker_segments")
            segment_count = c.fetchone()[0]
            print(f"   - Speaker segments: {segment_count}")
        else:
            print("✅ Database is already up to date. No migration needed.")
        
    except Exception as e:
        print(f"❌ Migration failed: {e}")
        conn.rollback()
    finally:
        conn.close()

def backup_database():
    """Create a backup of the existing database"""
    import shutil
    from datetime import datetime
    
    db_path = 'meetings.db'
    
    if os.path.exists(db_path):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_path = f'meetings_backup_{timestamp}.db'
        shutil.copy2(db_path, backup_path)
        print(f"💾 Backup created: {backup_path}")
        return backup_path
    return None

if __name__ == "__main__":
    print("=" * 60)
    print("Meeting Notetaker - Database Migration Tool")
    print("=" * 60)
    print()
    
    # Ask user if they want to backup first
    response = input("Create backup before migration? (recommended) [Y/n]: ").strip().lower()
    
    if response != 'n':
        backup_file = backup_database()
        if backup_file:
            print(f"✅ Backup saved. You can restore it with:")
            print(f"   cp {backup_file} meetings.db")
        print()
    
    # Run migration
    migrate_database()
    
    print()
    print("=" * 60)
    print("You can now run: streamlit run app.py")
    print("=" * 60)