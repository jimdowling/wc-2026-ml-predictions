"""Create and start the WC2026 Monte-Carlo Streamlit app on Hopsworks."""
import hopsworks

APP_NAME = "wc2026-simulator"
APP_PATH = "Users/meb10000/app.py"
ENV_NAME = "wc2026-app-env"

project = hopsworks.login()
apps = project.get_app_api()

# Recreate cleanly if an older version of the app already exists
existing = None
try:
    existing = apps.get_app(APP_NAME)
except Exception:
    existing = None
if existing is not None:
    print(f"Existing app '{APP_NAME}' found — stopping & deleting it.", flush=True)
    try:
        existing.stop()
    except Exception as e:
        print("  (stop) ", e, flush=True)
    existing.delete()

print(f"Creating app '{APP_NAME}' on env '{ENV_NAME}' ...", flush=True)
app = apps.create_app(
    name=APP_NAME,
    app_path=APP_PATH,
    environment=ENV_NAME,
    memory=2048,
    cores=1.0,
)

print("Starting app (not blocking on serving) ...", flush=True)
app.run(await_serving=False)

print(f"state={app.state}  serving={app.serving}", flush=True)
print("App submitted. Poll wait_app.py for the serving URL.", flush=True)
