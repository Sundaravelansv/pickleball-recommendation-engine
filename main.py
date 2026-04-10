from api import app
from core.db_manager import init_db

# This file is provided as an alternative entry point for Render.
# To run this using uvicorn:
# uvicorn main:app --host 0.0.0.0 --port $PORT

if __name__ == "__main__":
    import uvicorn
    import os
    
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
