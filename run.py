import sys
from streamlit.web import cli as stcli

print("Eagerly loading ML libraries on the main thread to prevent Windows crashes...")
# Import all heavy C-extension libraries and ML models here on the MAIN thread.
# This prevents the Windows 0xC0000005 access violation that occurs when these
# libraries are imported inside Streamlit's background worker threads.
import analyzer
analyzer.load_sentence_model()
analyzer.load_spacy_model()
analyzer.load_quantification_classifier()   # also triggers HF Hub download if needed
print("All models loaded successfully! Starting Streamlit...")

if __name__ == '__main__':
    sys.argv = ["streamlit", "run", "app.py"]
    sys.exit(stcli.main())
