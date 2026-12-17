import sys
import os

# Set project root path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gui_server import app

# Expose app for Vercel WSGI
if __name__ == "__main__":
    app.run()

