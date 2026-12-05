// Where the FastAPI backend lives. Behind nginx (:8080) and under uvicorn (/ui) the API is on the same origin.
window.API_URL = window.API_URL || (location.protocol === 'file:' ? 'http://localhost:8000' : location.origin);
