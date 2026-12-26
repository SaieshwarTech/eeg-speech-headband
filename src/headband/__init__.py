"""Six-word P300 selection for the EEG speech headband concept."""
WORDS = ["YES", "NO", "HELP", "PAIN", "WATER", "TOILET"]
SENTENCES = {
    "YES": "Yes.", "NO": "No.", "HELP": "Please help me.",
    "PAIN": "I am in pain.", "WATER": "I would like some water.",
    "TOILET": "I need the toilet.",
}
CHANNELS = ["F1", "F2", "C1", "C2", "C3", "B1", "B2", "B3"]  # forehead, crown, back
FS = 250          # samples per second
SOA = 0.5         # seconds between highlights: never below 0.5 (two per second)
MAX_PASSES = 10   # one pass = all six words once
