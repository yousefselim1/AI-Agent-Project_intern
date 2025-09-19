from flask import Flask
from flask_blueprint_workflow import workflow

def create_app():
    app = Flask(__name__)
    app.config.update({
        "WORK_DIR": "./work",
        "STEP_WAIT_SECONDS": 2.0,
        "API_BASE_URL": None,
        "API_KEY": None,
        # allow up to 50 MB PDFs (tweak if needed)
        "MAX_CONTENT_LENGTH": 50 * 1024 * 1024,
    })
    app.register_blueprint(workflow)

    @app.route("/")
    def index():
        return ('<meta http-equiv="refresh" content="0; url=/workflow/ui" />'
                '<p>Redirecting to <a href="/workflow/ui">/workflow/ui</a>…</p>')
    return app

if __name__ == "__main__":
    app = create_app()
    # IMPORTANT: disable the auto-reloader
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False, threaded=True)
