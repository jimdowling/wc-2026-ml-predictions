"""Clone python-app-pipeline and install the app's extra requirements."""
import hopsworks

ENV_NAME = "wc2026-app-env"
REQ_PATH = "Users/meb10000/inference-requirements.txt"

project = hopsworks.login()
env_api = project.get_environment_api()

env = env_api.get_environment(ENV_NAME)
if env is None:
    print(f"Cloning 'python-app-pipeline' -> '{ENV_NAME}' ...", flush=True)
    env = env_api.create_environment(
        ENV_NAME,
        description="python-app-pipeline + streamlit/xgboost for WC2026 simulator app",
        base_environment_name="python-app-pipeline",
        await_creation=True,
    )
    print("Environment created.", flush=True)
else:
    print(f"Environment '{ENV_NAME}' already exists; reusing.", flush=True)

print(f"Installing requirements from {REQ_PATH} (this takes a few minutes) ...", flush=True)
env.install_requirements(REQ_PATH, await_installation=True)
print("DONE: requirements installed.", flush=True)
