from flask import Flask, render_template, request
import os
import traceback

import_error = None
try:
    from model import recommend_watch
except Exception as e:
    recommend_watch = None
    import_error = traceback.format_exc()

# Since index.html and result.html are in the root directory, set template_folder to '.'
template_dir = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=template_dir)
app.config['PROPAGATE_EXCEPTIONS'] = True

@app.route("/")
def home():
    if import_error:
        return f"<pre>Import Error in model.py:\n{import_error}</pre>", 500
    try:
        return render_template("index.html")
    except Exception as e:
        return f"<pre>Render Error:\n{traceback.format_exc()}</pre>", 500

@app.route("/recommend", methods=["POST"])
def recommend():
    if import_error:
        return f"<pre>Import Error in model.py:\n{import_error}</pre>", 500
    try:
        user_input = {
            "case_material": request.form.get("case_material", "").strip(),
            "dial_color": request.form.get("dial_color", "").strip(),
            "diameter": request.form.get("diameter", "").strip(),
            "height": request.form.get("height", "").strip(),
            "wr": request.form.get("wr", "").strip()
        }

        recommendations = recommend_watch(user_input)
        return render_template("result.html", recommendations=recommendations)
    except Exception as e:
        return f"<pre>Recommend Error:\n{traceback.format_exc()}</pre>", 500

if __name__ == "__main__":
    app.run(debug=True)