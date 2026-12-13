import os

LOGIN_ATTEMPTS = 3


def login(token):
    """Log in to the Hugging Face Hub. Best effort: a failure only means slower, rate-limited downloads."""
    from huggingface_hub import login
    import time

    for attempt in range(1, LOGIN_ATTEMPTS + 1):
        try:
            login(token)
            print('HF login ok.')
            return True
        except Exception as e:
            print(f'HF login failed ({attempt}/{LOGIN_ATTEMPTS}): {e}')
            if attempt < LOGIN_ATTEMPTS:
                time.sleep(1)
    print('Continuing without logging in to Hugging Face.')
    return False


# An empty HF_TOKEN (docker compose passes an unset one through as "") means no token.
hf_token = os.environ.get('HF_TOKEN') or None

if hf_token is not None:
    if os.environ.get('HF_HUB_OFFLINE', '').strip().lower() in ('1', 'true', 'yes', 'on'):
        print('Offline mode: skipping Hugging Face login.')
    else:
        login(hf_token)
