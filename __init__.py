from flask import Flask

app = Flask(__name__)          # ← this line must exist and the variable must be named “app”

from app import routes         # keep this AFTER app is created
